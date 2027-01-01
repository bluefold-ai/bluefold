"""Train the CLI specialist and measure decisions and real local CLI outcomes."""

import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from yoomi import hard_negatives, routing, semantic_training

from . import cli_contrasts, cli_discovery, cli_joint, cli_tasks
from . import cli_research as cli
from .assistant import training_cases
from .cli_discovery import _read, _save
from .semantic_encoder import Encoder

_CHECK = Path(__file__).with_name("cli-transfer-check.json")
_DIGEST = "8bbedac2e742d0db19a60207540f078fd2d978fb7a13e808ff63331bcc657bb1"


def _top(scores, labels):
    if (
        len(scores) != len(labels)
        or len(labels) < 2
        or not all(map(math.isfinite, scores))
    ):
        raise ValueError("Require one finite similarity per command.")
    order = sorted(range(len(labels)), key=scores.__getitem__, reverse=True)
    return dict(
        response=labels[order[0]],
        gap=scores[order[0]] - scores[order[1]],
        top=[labels[i] for i in order[:3]],
    )


def _compare(rows, predictions):
    old = {r["id"] for r in rows if r["live"]["response"] == r["expected"]}
    new = {
        r["id"]
        for r, p in zip(rows, predictions, strict=True)
        if p["response"] == r["expected"]
    }
    return dict(
        correct=len(new),
        total=len(rows),
        fixed=sorted(new - old),
        regressed=sorted(old - new),
    )


def _checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _load(encoder, folder):
    import mlx.core as mx

    meta = _read(folder / "head.json")
    path = folder / "specialist.safetensors"
    if _checksum(path) != meta["checkpoint"]:
        raise ValueError("The trained checkpoint changed.")
    params = encoder.load(path)
    labels = meta["labels"]
    head = mx.array(meta["vectors"], dtype=mx.float32)
    if (
        len(labels) < 2
        or sorted(set(labels)) != labels
        or head.shape != (len(labels), 384)
        or not mx.all(mx.abs(mx.linalg.norm(head, axis=1) - 1) < 1e-4).item()
    ):
        raise ValueError("Check the specialist's labels and class vectors.")
    return (params, head), labels


def fit(encoder, training, augmented, dev, output, *, log=None):
    """Fixed ablation sequence. Only development is opened during fitting."""
    if not augmented or not all(r.get("rival") for r in augmented):
        raise ValueError("Require verified training pairs.")
    training_keys = {hard_negatives.key(r["input"]) for r in training + augmented}
    if any(hard_negatives.key(r["input"]) in training_keys for r in dev):
        raise ValueError("Duplicate input across training and development.")
    schedule = [
        ("frozen", False, 0, 0),
        ("more-data", True, 0, 0),
        ("tuned", False, 6, 0),
        ("tuned-more", True, 6, 0),
        ("contrast", True, 6, 0.5),
        ("matched", True, 6, 0),
        ("anchored", True, 6, 0.5),
    ]
    trials = {}
    texts = [r["input"] for r in dev]
    for name, more, epochs, weight in schedule:
        start = perf_counter_ns()
        model, report = semantic_training.train(
            encoder,
            training + augmented if more else training,
            epochs=epochs,
            pair_weight=weight,
            contrast_only=name in ("matched", "anchored"),
        )
        scores = semantic_training.scores(encoder, model, texts)
        predictions = [_top(s, report["labels"]) for s in scores]
        result = _compare(dev, predictions)
        trials[name] = dict(
            result,
            fit=report,
            outputs=predictions,
            seconds=(perf_counter_ns() - start) / 1e9,
        )
        if log:
            log(
                name,
                result["correct"],
                result["fixed"],
                len(result["regressed"]),
                report["loss"][-1:],
            )
    # The paired training treatment is prespecified. Controls do not silently
    # replace it when its results are unfavorable.
    path = output / "specialist.safetensors"
    encoder.save(path, model[0])
    _save(
        output / "head.json",
        dict(
            labels=report["labels"],
            vectors=model[1].tolist(),
            checkpoint=_checksum(path),
        ),
    )
    restored, labels = _load(encoder, output)
    if semantic_training.scores(encoder, restored, texts) != scores:
        raise ValueError("Restored model differs from training.")
    return dict(
        treatment="anchored", labels=labels, trials=trials, ids=[r["id"] for r in dev]
    )


def _history(records, previous):
    rows = records["regression"] + records["validation"]
    for r in previous["validation"]:
        rows.append(
            dict(
                id=r["id"],
                input=r["input"],
                expected=r["expected"],
                required=r["required"],
                live=dict(response=r["baseline"], called=r["called"], cost=r["pairs"]),
            )
        )
    return rows


def _unique(rows):
    if len({r["id"] for r in rows}) != len(rows) or len(
        {hard_negatives.key(r["input"]) for r in rows}
    ) != len(rows):
        raise ValueError("Do not reuse requests or IDs across training and evaluation.")


def _fresh(used, labels):
    if _checksum(_CHECK) != _DIGEST:
        raise ValueError("The independent benchmark changed.")
    rows = _read(_CHECK)
    if Counter(r["expected"] for r in rows) != Counter({k: 5 for k in labels}):
        raise ValueError("Invalid class balance in the independent benchmark.")
    _unique(used + rows)
    return rows


def cutoff(dev, fit):
    """Strictly clear the largest erroneous development gap, rounded up."""
    if not dev or fit["ids"] != [r["id"] for r in dev]:
        raise ValueError("Use the same development requests for calibration.")
    outputs = fit["trials"][fit["treatment"]]["outputs"]
    errors = [
        p["gap"]
        for p, r in zip(outputs, dev, strict=True)
        if p["response"] != r["expected"]
    ]
    return math.ceil(100 * max(errors, default=0)) / 100


def cascade(predict, reference, threshold):
    def route(text):
        p = predict(text)
        direct = p["gap"] > threshold
        answer = (
            dict(response=p["response"], called=False, cost=0)
            if direct
            else reference(text)
        )
        return dict(
            answer, direct=direct, specialist=p["response"], gap=p["gap"], top=p["top"]
        )

    return route


def _time(fn, text):
    start = perf_counter_ns()
    value = fn(text)
    return value, cli_joint._ms(start)


def _measure(rows, reference, candidate, quick, slow):
    result = []
    for i, row in enumerate(rows):
        text = row["input"]
        if i % 2:
            old, old_ms = _time(reference, text)
            new, new_ms = _time(candidate, text)
        else:
            new, new_ms = _time(candidate, text)
            old, old_ms = _time(reference, text)
        keys = ("response", "called", "cost")
        if "live" in row and any(old[k] != row["live"][k] for k in keys):
            raise ValueError(f"Baseline changed on {row['id']}.")
        if not new["direct"] and any(old[k] != new[k] for k in keys):
            raise ValueError("Fallback must reproduce the unmodified route.")
        # The full-list control is graded independently outside both timers.
        q = quick(text)
        required = (
            row["required"]
            if "required" in row
            else slow(text, q).response == row["expected"]
        )
        result.append(
            dict(
                id=row["id"],
                input=text,
                expected=row["expected"],
                required=required,
                fast=q.response,
                baseline=old["response"],
                baselinePairs=old["cost"],
                baselineMs=old_ms,
                response=new["response"],
                direct=new["direct"],
                specialist=new["specialist"],
                gap=new["gap"],
                top=new["top"],
                elapsedMs=new_ms,
                pairs=new["cost"],
                fixedPairs=q.cost if new["called"] else 0,
            )
        )
    return result


def summarize(rows):
    return dict(
        cli_discovery.compare_routes(rows),
        direct=sum(r["direct"] for r in rows),
        specialist=sum(r["specialist"] == r["expected"] for r in rows),
        top3=sum(r["expected"] in r["top"] for r in rows),
    )


def decision(splits, workflows):
    reasons = [f"{k}: {why}" for k, v in splits.items() for why in v["reasons"]]
    for key in ("development", "validation"):
        if key in splits and splits[key]["correct"] <= splits[key]["baseline"]:
            reasons.append(f"{key}: no quality improvement")
    if workflows:
        old, new = workflows["baseline"], workflows["candidate"]
        if (
            not new["total"]
            or old["total"] != new["total"]
            or old["sha256"] != new["sha256"]
            or new["failed"]
            or new["passed"] != new["total"]
        ):
            reasons.append("Unverified CLI tasks")
    complete = {"development", "regression", "validation"} <= splits.keys() and bool(
        workflows
    )
    return dict(
        decision="blocked" if reasons else "review" if complete else "needs_validation",
        reasons=reasons,
        splits=splits,
    )


def evaluate(root, output, encoder, scorer, *, validate=False, log=None):
    data = training_cases(include_validation=False)
    records = _read(root / "p28/recordings.json")
    dev = records["development"]
    known = _history(records, _read(root / "p30/measurements.json"))
    used = data["training"] + _read(output / "screened.json")["examples"] + dev + known
    _unique(used)
    model, labels = _load(encoder, output)
    training = _read(output / "training.json")
    if labels != training["labels"] or labels != sorted(cli_discovery._catalog()):
        raise ValueError("Wrong specialist for this command set.")
    threshold = cutoff(dev, training)
    base, _ = cli._ordinary(data)
    quick, slow = cli_joint.predictors(data["training"], base, scorer)
    policy = cli_discovery._policy(records)
    reference = routing.bind(policy, quick, slow)

    def predict(text):
        return _top(semantic_training.scores(encoder, model, [text])[0], labels)

    candidate = cascade(predict, reference, threshold)
    plan = dict(
        treatment=training["treatment"],
        threshold=threshold,
        checkpoint=_checksum(output / "specialist.safetensors"),
        head=_checksum(output / "head.json"),
        validation=_DIGEST,
        workflows=cli_tasks._DIGEST,
        fallback=policy,
    )
    _save(output / "gate.json", plan)
    splits = {}
    measurements = {}
    workflows = {}

    def measure(key, rows):
        measurements[key] = _measure(rows, reference, candidate, quick, slow)
        splits[key] = summarize(measurements[key])
        _save(output / "measurements.json", measurements)
        if log:
            log(key, splits[key])

    # Fail before opening either reserved suite if the live model or archived
    # fallback does not reproduce development decisions.
    predict(data["training"][0]["input"])
    slow(data["training"][0]["input"], quick(data["training"][0]["input"]))
    measure("development", dev)
    batch = training["trials"][training["treatment"]]["outputs"]
    for a, b in zip(batch, measurements["development"], strict=True):
        if a["response"] != b["specialist"] or (a["gap"] > threshold) != b["direct"]:
            raise ValueError("Batch and live development decisions differ.")
    measure("regression", known)
    if validate:
        fresh = _fresh(used, labels)
        _unique(used + fresh + cli_tasks.requests())
        measure("validation", fresh)
        for key, fn in (("baseline", reference), ("candidate", candidate)):
            workflows[key] = cli_tasks.run(lambda text, fn=fn: fn(text)["response"])
            _save(output / "workflows.json", workflows)
            if log:
                log(key, "verified", workflows[key]["passed"], workflows[key]["failed"])
    report = decision(splits, workflows)
    _save(output / "cli.json", report)
    return report


def main():
    import os

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dist"))
    for name in ("output", "encoder", "onnx", "reranker", "llama", "writer"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Also run the reserved paired questions and CLI workflows",
    )
    args = parser.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TRANSFORMERS_OFFLINE="1"
    )
    import mlx.core as mx

    mx.set_cache_limit(128 * 1024**2)
    output = args.output
    output.mkdir(exist_ok=False, parents=True)
    training = training_cases(include_validation=False)["training"]
    encode = cli_discovery._encoder(args.onnx)
    proposals = cli_contrasts.synthesize(
        output, training, encode, args.llama, args.writer, log=print
    )
    scorer = cli_discovery.cli_reranker.scorer(args.reranker, cache_prefix=True)
    screened = cli_contrasts.screen(training, proposals, encode, scorer)
    _save(output / "screened.json", screened)
    dev = _read(args.root / "p28/recordings.json")["development"]
    encoder = Encoder(args.encoder)
    _save(
        output / "training.json",
        fit(encoder, training, screened["examples"], dev, output, log=print),
    )
    report = evaluate(
        args.root, output, encoder, scorer, validate=args.validate, log=print
    )
    print(report["decision"], report["reasons"])


if __name__ == "__main__":
    main()
