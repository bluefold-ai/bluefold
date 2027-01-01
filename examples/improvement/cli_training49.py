"""Measure two teachers, validate demonstrations and train a local action model."""

import math
import shutil
from collections import defaultdict
from time import perf_counter

from yoomi import adapter_training, benchmark, post_training

from . import cli_acceptance44 as old
from . import cli_acceptance45 as pairs
from . import cli_demos47 as demos
from . import cli_guard43
from . import cli_student48 as student
from . import cli_teacher46 as teacher
from .assistant import training_cases
from .cli_discovery import _read, _save
from .cli_signals43 import _digest

CONTEXTS = ("plain", "docs")
TEACHERS = {"small": teacher.SMALL, "large": teacher.LARGE}
ARCHIVES = {
    "p44/blind": "ee317b1b5f7c8386d7485351edbcebc82aaf0fa7d7ee910c71799ebed46f19b8",
    "p45/blind": "80bb3473327df605b557763ea3be5a2cd5c53993d9960adcdcfee7139bf10b34",
    "p45/signals": "507ec87b69e6e3be041c7679d5db8b8a490eaedcb85b2a66bb65dcca00369b29",
    "p45/measurements": "2e292a523e27f93ba6518410a1757bf775fdf1f433d033d4904cd61188190449",
}
EPS = 1e-6
RANK = 32
STAGES = ("base", "sft", "distilled", "verified", "dpo", "reward")


def inputs(rows):
    return [dict(id=r["id"], input=r["input"]) for r in rows]


def data(folder, fresh=None):
    prior = cli_guard43.cases(folder)
    foundation = (
        training_cases(include_validation=False)["training"]
        + prior["legacy"]
        + prior["development"]
    )
    train = foundation + demos.demos()
    dev = old.requests() + pairs.requests()
    splits = dict(train=train, dev=dev)
    if fresh is not None:
        splits["acceptance"] = fresh
    if benchmark.separation(splits)["nearPairs"]:
        raise ValueError("Training and evaluation requests overlap.")
    return train, dev


def history(root, folder):
    def read(name):
        path = root / (name + ".json")
        if student.checksum(path) != ARCHIVES[name]:
            raise ValueError("Changed pre-study predictions.")
        return _read(path)

    read("p45/measurements")
    shutil.copyfile(root / "p45/measurements.json", folder / "measurements.json")
    signals = read("p45/signals")["signals"]
    signals.update(read("p44/blind")["document"]["primary"]["signals"])
    signals.update(read("p45/blind")["document"]["controls"]["primary"]["signals"])
    record = {
        k: dict(label=v["primary"], ms=v["primaryMs"]) for k, v in signals.items()
    }
    _save(folder / "baseline.json", record)


def gold_dev():
    a = old.evaluate({k: c.action.split()[0] for k, c in old._cases().items()})
    b = pairs.evaluate({k: c.task.action.split()[0] for k, c in pairs._cases().items()})
    return a | b


def panel(folder):
    rows = _read(folder / "gold-dev.json")
    cases = {k: c for k, c in old._cases().items()} | {
        k: c.task for k, c in pairs._cases().items()
    }
    if rows.keys() != cases.keys():
        raise ValueError("Incomplete development fixtures.")
    expected = {}
    for k, c in cases.items():
        r = rows[k]
        expected[k] = c.action.split()[0]
        if (
            r["passed"] is not True
            or r["stage"] != "passed"
            or r["prediction"] != expected[k]
            or r["expected"] != expected[k]
            or r["expectedExit"] != c.exit
            or r["exitCode"] != c.exit
        ):
            raise ValueError(
                "The declared command must complete the development workflow."
            )
    groups = {k: k for k in old._cases()} | {
        k: c.group for k, c in pairs._cases().items()
    }
    return expected, groups


def collect(folder, *, root, small, large, server, model):
    import mlx.core as mx

    folder.mkdir(parents=True, exist_ok=False)
    history(root, folder)
    train, dev = data(folder)
    _save(folder / "gold-dev.json", gold_dev())
    for name, path in (("small", small), ("large", large)):
        for kind in CONTEXTS:
            doc = teacher.collect(dev, server, path, docs=kind == "docs")
            _save(folder / f"teacher-{name}-{kind}.json", doc)
    rows = demos.demos()
    doc = teacher.collect(inputs(rows), server, large, docs=True)
    _save(folder / "teacher-train.json", doc)
    for source, answers in [
        ("teacher", {k: r["label"] for k, r in doc["records"].items()}),
        ("gold", {r["id"]: r["expected"] for r in rows}),
    ]:
        _save(folder / f"demos-{source}.json", demos.execute(answers))
    for kind in CONTEXTS:
        net = student.Student(model, docs=kind == "docs")
        for split, rs in [("dev", dev), ("train", train)]:
            doc, f = net.record(inputs(rs))
            mx.save_safetensors(str(folder / f"{split}-{kind}.safetensors"), f)
            _save(folder / f"{split}-{kind}.json", doc)
        del net


def inspect(folder):
    train, dev = data(folder)
    expected, groups = panel(folder)

    def load(name, kind, rs, file):
        doc = _read(folder / file)
        if doc["modelSHA256"] != TEACHERS[name] or doc["docs"] is not (kind == "docs"):
            raise ValueError("Wrong teacher or context.")
        return teacher.verify(doc, rs)

    matrix = {
        name: {
            kind: load(name, kind, dev, f"teacher-{name}-{kind}.json")
            for kind in CONTEXTS
        }
        for name in TEACHERS
    }
    diagnosis = post_training.diagnose(expected, groups, matrix)
    rows = demos.demos()
    answers = load("large", "docs", inputs(rows), "teacher-train.json")
    labels = {k: r["label"] for k, r in answers.items()}
    verified = {}
    for source, choices in (
        ("teacher", labels),
        ("gold", {r["id"]: r["expected"] for r in rows}),
    ):
        evidence = _read(folder / f"demos-{source}.json")
        demos.validate(choices, evidence)
        verified[source] = post_training.curate(rows, choices, evidence)
    if verified["gold"]["discarded"]:
        raise ValueError("A required reference execution failed.")
    return dict(
        diagnosis=diagnosis,
        verified=verified,
        teacherChoices=labels,
        trainingCount=len(train),
        developmentCount=len(dev),
    )


def check_record(doc, rows, kind):
    if (
        doc["requests"] != _digest(inputs(rows))
        or doc["docs"] is not (kind == "docs")
        or set(doc["records"]) != {r["id"] for r in rows}
    ):
        raise ValueError("Student input or context changed.")
    for r in doc["records"].values():
        if (
            type(r["ms"]) not in (float, int)
            or not 0 < r["ms"] < math.inf
            or len(r["scores"]) != len(student.LABELS)
            or not all(
                type(s) in (float, int) and math.isfinite(s) for s in r["scores"]
            )
        ):
            raise ValueError("Invalid student timing or score.")
    return doc["records"]


def top(scores, ms):
    first, second = sorted(range(len(scores)), key=lambda i: -scores[i])[:2]
    return dict(
        label=student.LABELS[first], margin=scores[first] - scores[second], ms=ms
    )


def _stages(train, features, screen):
    """The student sees gold workflows only in the verified and alignment arms."""
    import mlx.core as mx

    targets = [student.LABELS.index(r["expected"]) for r in train]
    accepted = set(screen["verified"]["teacher"]["accepted"])
    start = len(train) - len(demos.demos())

    def subset(ix):
        return {**features, **{k: features[k][ix] for k in ("x", "h")}}

    def learn(ix, **opts):
        t = perf_counter()
        adapter, stats = adapter_training.fit(
            subset(mx.array(ix)), [targets[i] for i in ix], rank=RANK, eps=EPS, **opts
        )
        stats.update(seconds=perf_counter() - t, examples=len(ix))
        return adapter, stats

    yield "base", None, {}
    standard = list(range(start))
    all_rows = list(range(len(train)))
    distilled = standard + [i for i in all_rows[start:] if train[i]["id"] in accepted]
    for name, ix in [
        ("sft", standard),
        ("distilled", distilled),
        ("verified", all_rows),
    ]:
        adapter, stats = learn(ix, steps=800, rate=0.0008)
        yield name, adapter, stats
    # Both alignment trials start from the same verified SFT checkpoint.
    groups = defaultdict(list)
    prefs = {}
    ref = adapter_training.logits(**features, eps=EPS, adapter=adapter).tolist()
    for i in all_rows[start:]:
        row = train[i]
        groups[row["group"]].append(i)
        rejected = student.LABELS.index(screen["teacherChoices"][row["id"]])
        if rejected == targets[i]:
            rejected = max(
                (j for j in range(len(student.LABELS)) if j != targets[i]),
                key=ref[i].__getitem__,
            )
        prefs[i] = rejected
    for name, extra in (
        ("dpo", dict(preferences=prefs)),
        ("reward", dict(verified_groups=list(groups.values()))),
    ):
        aligned, stats = learn(
            all_rows, initial=adapter, steps=120, rate=0.00005, **extra
        )
        yield name, aligned, stats


def fit(folder):
    import mlx.core as mx

    train, dev = data(folder)
    screen = inspect(folder)
    _save(folder / "screen.json", screen)
    results = {}
    for kind in CONTEXTS:
        matrices = {}
        timings = {}
        for split, rows in (("train", train), ("dev", dev)):
            raw = check_record(_read(folder / f"{split}-{kind}.json"), rows, kind)
            features = mx.load(str(folder / f"{split}-{kind}.safetensors"))
            scores = adapter_training.logits(**features, eps=EPS)
            stored = mx.array([raw[r["id"]]["scores"] for r in rows])
            if not mx.allclose(scores, stored, atol=0.001).item():
                raise ValueError(
                    "Frozen student features do not match the recorded logits."
                )
            matrices[split] = features
            timings.update({k: r["ms"] for k, r in raw.items()})
        for stage, a, stats in _stages(train, matrices["train"], screen):
            name = f"{kind}-{stage}"
            if a is not None:
                mx.save_safetensors(str(folder / f"{name}.safetensors"), a)
            records = {}
            for split, rows in (("train", train), ("dev", dev)):
                f = matrices[split]
                if split == "train":
                    scores = adapter_training.logits(**f, eps=EPS, adapter=a).tolist()
                    records.update(
                        {
                            r["id"]: top(z, timings[r["id"]])
                            for r, z in zip(rows, scores, strict=True)
                        }
                    )
                else:
                    # Conservatively charge a full extra readout on adapted arms.
                    for i, r in enumerate(rows):
                        t = perf_counter()
                        z = adapter_training.logits(
                            f["x"][i : i + 1],
                            f["h"][i : i + 1],
                            f["readout"],
                            f["norm"],
                            EPS,
                            a,
                        )[0].tolist()
                        overhead = (perf_counter() - t) * 1000 if a is not None else 0.0
                        records[r["id"]] = top(z, timings[r["id"]] + overhead)
            results[name] = dict(records=records, training=stats)
            print(name, stats, flush=True)
    _save(folder / "students.json", results)
