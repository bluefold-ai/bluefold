"""Train small semantic heads and record one warm prediction per request."""

import argparse
import shutil
from pathlib import Path
from time import perf_counter

from yoomi import benchmark, intent_learning, protected_search

from . import cli_acceptance43, cli_cues44, cli_signals43, cli_teach44
from . import cli_guard43 as study
from .assistant import training_cases
from .cli_discovery import _read, _save
from .cli_semantic import Encoder, _time
from .cli_signals43 import _digest

# All P43 P28 predictions, including the now-public 20 former holdout cases.
_P28 = "2de7d88c60659909ae9f70c86d0b146e0adf5a41a885acf878613f7ebf3b856f"
ARMS = ("plain", "cues", "teacher", "combined")


def cases(folder):
    data = study.cases(folder)
    old = cli_acceptance43._cases()
    data["prior"] = [
        dict(r, expected=old[r["id"]].action.split()[0])
        for r in cli_acceptance43.requests()
    ]
    return data


def training(folder, data):
    extra = cli_teach44.verify(folder, _read(folder / "teacher.json"))
    samples = training_cases(include_validation=False)["training"]
    synthetic = [dict(id=f"teacher-{i}", **r) for i, r in enumerate(extra)]
    if (
        not extra
        or benchmark.separation(
            dict(existing=study.requests(data) + samples, synthetic=synthetic)
        )["nearPairs"]
    ):
        raise ValueError("Require fresh teacher examples.")
    return samples + data["legacy"], synthetic


_RULES = "c098978f142c5f07be1e13bf43e9092c684956383792830dcfede279e48a50a7"
_P43 = "35aa660ce2a179b58293fa1cce0012eea432c2103353111b7249c58e6f26f7e7"


def seed(rules):
    if _digest(rules) != _RULES:
        raise ValueError("Use the frozen P43 rules.")
    return protected_search.Policy.load(study.CONTRACT, rules)


def reference(folder, rows):
    doc = _read(folder / "signals.json")
    policy = seed(doc["metadata"]["rules"])
    signals = cli_signals43.verify(rows, doc, rules=policy.export())
    if (
        _digest({k: v["primary"] for k, v in signals.items()}) != _P28
        or _digest(study.routing(policy, signals)[0]) != _P43
    ):
        raise ValueError("The recorded P28 or P43 decisions changed.")
    return signals, policy


def _encode(model, params, texts):
    return model.encode(params, *model.prepare(texts)).tolist()


def fit(encoder, samples, extra):
    enc = Encoder(encoder)
    params = enc.initial()
    all_rows = samples + extra
    x = []
    for i in range(0, len(all_rows), 32):
        x.extend(_encode(enc, params, [r["input"] for r in all_rows[i : i + 32]]))
    cues = [cli_cues44.cues(r["input"]) for r in all_rows]
    targets = [r["expected"] for r in all_rows]
    heads = {}
    for name in ARMS:
        n = len(samples) if name in ("plain", "cues") else len(all_rows)
        features = cues[:n] if name in ("combined", "cues") else [()] * n
        heads[name] = intent_learning.fit(study.CONTRACT, x[:n], features, targets[:n])
    return heads


def predict(encoder, heads, rows):
    """One shared encoding. Time the complete combined path before any ablations."""
    if not rows:
        return dict(heads=_digest(heads), requests=_digest(rows), records={})
    cli_signals43._inputs(rows)
    enc = Encoder(encoder)
    params = enc.initial()
    models = {k: intent_learning.predictor(study.CONTRACT, h) for k, h in heads.items()}

    def combined(text):
        vector = _encode(enc, params, [text])[0]
        cues = cli_cues44.cues(text)
        return models["combined"](vector, cues), vector, cues

    combined("What is the next action?")
    records = {}
    for row in rows:
        (main, vector, cues), elapsed = _time(combined, row["input"])
        scores = {k: fn(vector, cues) for k, fn in models.items() if k != "combined"}
        records[row["id"]] = dict(ms=elapsed, combined=main, **scores)
    return dict(heads=_digest(heads), requests=_digest(rows), records=records)


def checked(heads, rows, measurements):
    records = measurements["records"]
    if (
        measurements["heads"] != _digest(heads)
        or measurements["requests"] != _digest(rows)
        or records.keys() != {r["id"] for r in rows}
    ):
        raise ValueError("Changed head, inputs or recorded prediction IDs.")
    policy = intent_learning.Policy(study.CONTRACT)
    for rec in records.values():
        if (
            rec.keys() != {*heads, "ms"}
            or not cli_signals43._time(rec["ms"])
            or rec["ms"] <= 0
        ):
            raise ValueError("Supply a positive elapsed time and one score per head.")
        for name in heads:
            policy.apply(study.CONTRACT.labels[0], **rec[name])
    return records


def collect(folder, previous, teacher, **paths):
    folder.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(previous / "measurements.json", folder / "measurements.json")
    shutil.copyfile(teacher, folder / "teacher.json")
    data = cases(folder)
    rows = study.requests(data)
    rules = seed(_read(previous / "search.json")["search"]["rules"]).export()
    _save(folder / "signals.json", cli_signals43.collect(rows, rules=rules, **paths))
    reference(folder, rows)
    train, extra = training(folder, data)
    start = perf_counter()
    heads = fit(paths["encoder"], train, extra)
    elapsed = perf_counter() - start
    _save(folder / "heads.json", heads)
    doc = predict(paths["encoder"], heads, rows)
    checked(heads, rows, doc)
    _save(folder / "scores.json", dict(doc, fitSeconds=elapsed))
    print(len(train), len(extra), "training inputs,", len(rows), "protected decisions")


def model_args(parser):
    parser.add_argument("--root", type=Path, default=Path("dist"))
    for name in ("encoder", "reranker", "server", "model"):
        parser.add_argument("--" + name, type=Path, required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "previous", "teacher"):
        parser.add_argument("--" + name, type=Path, required=True)
    model_args(parser)
    collect(**vars(parser.parse_args()))
